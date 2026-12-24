"""Local, private, push-to-talk speech-to-text powered by faster-whisper (CTranslate2 int8 on CPU).

Security invariants:
  - Audio never leaves the machine: zero cloud STT, zero network calls during transcription.
  - No implicit downloads: `WhisperModel(..., local_files_only=True)` only loads pre-downloaded models pinned by
    exact Systran commit SHA via `python -m ml_researcher.stt download`.
  - Untrusted WAV parsing uses stdlib `wave` only (hard byte cap, RIFF/WAVE PCM16, 1-2 ch, 8-48 kHz, frame-count
    consistency, duration bounds); never hands raw bytes to ffmpeg or PyAV.
  - In-memory processing only; never logs audio bytes or transcript text (metadata only).
  - Non-blocking singleton lock (one transcription at a time); read-only SQLite check for active Lab runs.

CLI:
    python -m ml_researcher.stt download [--model base.en|small.en]
    python -m ml_researcher.stt check
    python -m ml_researcher.stt bench FILE.wav [--model base.en|small.en]
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import gc
import importlib.util
import io
import logging
import os
import re
import resource
import sqlite3
import struct
import sys
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config

log = logging.getLogger("ml_researcher.stt")

# Pinned Systran CTranslate2 models: model_name -> (hf_repo_id, full_commit_sha). No free-form repo IDs allowed.
PINNED_MODELS: dict[str, tuple[str, str]] = {
    "base.en": ("Systran/faster-whisper-base.en", "3d3d5dee26484f91867d81cb899cfcf72b96be6c"),
    "small.en": ("Systran/faster-whisper-small.en", "d1d751a5f8271d482d14ca55d9e2deeebbae577f"),
}

ALLOW_PATTERNS: tuple[str, ...] = (
    "config.json",
    "model.bin",
    "tokenizer.json",
    "preprocessor_config.json",
    "vocabulary.*",
)

MAX_AUDIO_BYTES = 12 * 1024 * 1024  # 12 MB hard cap before parsing untrusted WAV bytes
MIN_AUDIO_SECONDS = 0.3
TARGET_SAMPLE_RATE = 16_000
MIN_SAMPLE_RATE = 8_000
MAX_SAMPLE_RATE = 48_000
NO_SPEECH_PROB_THRESHOLD = 0.6

# Fixed constant of ML terms to bias Whisper decoding; NEVER built from the user's notes or history.
ML_HOTWORDS = (
    "PyTorch, arXiv, transformer, LoRA, ViT, JEPA, LangGraph, softmax, KL divergence, "
    "backpropagation, AdamW, RoPE, RMSNorm, SwiGLU, FlashAttention, ELBO, MCMC, "
    "diffusion, autoencoder, eigenvalue, Jacobian, Hessian, CUDA, CTranslate2"
)

_HALLUCINATION_EXACT = frozenset({
    "applause",
    "blank audio",
    "bye",
    "bye bye",
    "goodbye",
    "like and subscribe",
    "mbc news",
    "music",
    "please subscribe",
    "see you next time",
    "silence",
    "subscribe",
    "thank you",
    "thank you for watching",
    "thank you so much",
    "thank you very much",
    "thanks",
    "thanks for watching",
    "you",
})
_HALLUCINATION_RE = re.compile(
    r"^(?:(?:subtitles|captions|transcribed|translated)\s+by\b.*|"
    r"(?:thank(?:s|\s+you)(?:\s+so\s+much|\s+very\s+much)?(?:\s+for\s+watching)?)|"
    r"(?:www\.|https?://)\S+)$",
    re.I,
)

_lock = threading.Lock()
_model_cache: tuple[str, object] | None = None
IDLE_SECONDS = 300                      # a loaded model holds ~175 MB (base.en): let go after this long without use
_idle_timer: threading.Timer | None = None


class STTError(RuntimeError):
    """Clean, user-facing speech-to-text error (never carries raw tracebacks or secrets)."""


@dataclass(frozen=True)
class Transcript:
    text: str
    duration_s: float
    latency_s: float
    model: str


def _validate_model_name(model_name: str | None = None) -> str:
    name = (model_name if model_name is not None else config.STT_MODEL).strip()
    if name not in PINNED_MODELS:
        allowed = ", ".join(PINNED_MODELS)
        raise STTError(f"Unknown STT model '{name}'. Choose one of: {allowed}.")
    return name


def model_dir(model_name: str | None = None) -> Path:
    name = _validate_model_name(model_name)
    return config.STT_MODEL_DIR / name


def _model_files_present(mdir: Path) -> bool:
    if not mdir.is_dir():
        return False
    required = ("config.json", "model.bin", "tokenizer.json")
    if not all((mdir / f).is_file() for f in required):
        return False
    return (mdir / "vocabulary.txt").is_file() or (mdir / "vocabulary.json").is_file()


def _package_importable() -> bool:
    try:
        return importlib.util.find_spec("faster_whisper") is not None
    except (ImportError, ValueError):
        return False


def available(model_name: str | None = None) -> bool:
    """True when `faster-whisper` is importable AND the configured pinned model's files exist locally."""
    if not _package_importable():
        return False
    try:
        return _model_files_present(model_dir(model_name))
    except STTError:
        return False


def _require_model_dir(model_name: str) -> Path:
    mdir = model_dir(model_name)
    if not _model_files_present(mdir):
        raise STTError(
            f"Whisper model '{model_name}' is not installed locally in {mdir}. "
            f"Download it once with: python -m ml_researcher.stt download --model {model_name}"
        )
    return mdir


def _is_silence_hallucination(text: str) -> bool:
    cleaned = " ".join(re.sub(r"[^\w\s./:-]+", " ", text).strip().lower().split())
    cleaned = cleaned.strip(" .,-:;")
    if not cleaned:
        return True
    if cleaned in _HALLUCINATION_EXACT:
        return True
    return bool(_HALLUCINATION_RE.match(cleaned))


def _norm_words(words: list[str]) -> list[str]:
    return [re.sub(r"^[^\w]+|[^\w]+$", "", w).lower() for w in words]


def _trailing_prefix_len(norm: list[str], end: int, pat: list[str] | tuple[str, ...]) -> int:
    """Length of a partial repeat of `pat` immediately following `end` (at least 2 words, or reaching end-of-text)."""
    k = 0
    while k < len(pat) - 1 and end + k < len(norm) and norm[end + k] == pat[k]:
        k += 1
    if k >= 2 or (k >= 1 and end + k == len(norm)):
        return k
    return 0


def _collapse_repetition(text: str) -> tuple[str, bool]:
    """Detect and collapse degenerate Whisper n-gram repetition loops (2-6 word n-grams).

    Triggers when either:
      1. Any 2-6 word n-gram repeats 4 or more times in a row; or
      2. In a transcript of 12+ words, one 2-6 word n-gram accounts for >50% of all words.

    Collapses repeats to a single occurrence if >= 3 words remain; otherwise raises
    `STTError("Didn't catch that, try again")`.
    """
    words = text.split()
    if len(words) < 4:
        return text, False

    collapsed = False

    # 1. Collapse any 2-6 word n-gram repeated >= 4 times consecutively (smallest period first).
    while True:
        norm = _norm_words(words)
        found: tuple[int, int, int, list[str]] | None = None
        for n in range(2, 7):
            if len(norm) < n * 4:
                continue
            for i in range(len(norm) - n * 4 + 1):
                pat = norm[i : i + n]
                if not all(pat):
                    continue
                count = 1
                while i + (count + 1) * n <= len(norm) and norm[i + count * n : i + (count + 1) * n] == pat:
                    count += 1
                if count >= 4:
                    found = (i, n, count, pat)
                    break
            if found:
                break
        if not found:
            break
        i, n, count, pat = found
        end = i + count * n
        tail_k = _trailing_prefix_len(norm, end, pat)
        keep_end = i + tail_k if tail_k else i + n
        words = words[:keep_end] + words[end + tail_k :]
        collapsed = True

    # 2. If transcript still has 12+ words and any 2-6 word n-gram covers >50% of words, collapse it.
    while len(words) >= 12:
        norm = _norm_words(words)
        dominant: tuple[int, tuple[str, ...], list[int]] | None = None
        for n in range(2, 7):
            seen_pats: set[tuple[str, ...]] = set()
            for i in range(len(norm) - n + 1):
                pat = tuple(norm[i : i + n])
                if pat in seen_pats or not all(pat):
                    continue
                seen_pats.add(pat)
                positions: list[int] = []
                j = 0
                while j <= len(norm) - n:
                    if tuple(norm[j : j + n]) == pat:
                        positions.append(j)
                        j += n
                    else:
                        j += 1
                if len(positions) >= 2 and (len(positions) * n) > (len(norm) * 0.5):
                    dominant = (n, pat, positions)
                    break
            if dominant:
                break
        if not dominant:
            break
        n, pat, positions = dominant
        # Check if all occurrences are contiguous and end with a trailing partial repeat of `pat`
        contiguous = all(positions[k + 1] == positions[k] + n for k in range(len(positions) - 1))
        if contiguous:
            start = positions[0]
            end = positions[-1] + n
            tail_k = _trailing_prefix_len(norm, end, pat)
            keep_end = start + tail_k if tail_k else start + n
            words = words[:keep_end] + words[end + tail_k :]
        else:
            # Scattered repeats: Whisper loops start partway through and run to the end,
            # so truncate where the second occurrence starts rather than leaving orphan filler words behind.
            words = words[: positions[1]]
        collapsed = True

    if not collapsed:
        return text, False

    if len(words) < 3:
        raise STTError("Didn't catch that, try again")
    return " ".join(words).strip(), True


def decode_wav(data: bytes, max_seconds: float | None = None) -> np.ndarray:
    """Strictly parse untrusted RIFF/WAVE PCM16 bytes using stdlib `wave` only into float32 mono at 16 kHz."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise STTError("Invalid audio payload.")
    raw = bytes(data)
    if not raw:
        raise STTError("Audio clip is empty.")
    if len(raw) > MAX_AUDIO_BYTES:
        mb = MAX_AUDIO_BYTES // (1024 * 1024)
        raise STTError(f"Audio clip exceeds the {mb} MB size limit.")
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise STTError("Unsupported audio format: expected an uncompressed RIFF/WAVE (.wav) clip.")

    limit_s = float(config.STT_MAX_SECONDS if max_seconds is None else max_seconds)
    try:
        with wave.open(io.BytesIO(raw), "rb") as wf:
            comptype = wf.getcomptype()
            sampwidth = wf.getsampwidth()
            n_channels = wf.getnchannels()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()

            if comptype != "NONE":
                raise STTError("Unsupported WAV compression: only uncompressed PCM audio is accepted.")
            if sampwidth != 2:
                raise STTError("Unsupported WAV bit depth: only 16-bit PCM audio is accepted.")
            if n_channels not in (1, 2):
                raise STTError(f"Unsupported WAV channel count ({n_channels}): expected mono or stereo.")
            if not (MIN_SAMPLE_RATE <= sample_rate <= MAX_SAMPLE_RATE):
                raise STTError(
                    f"Unsupported WAV sample rate ({sample_rate} Hz): expected {MIN_SAMPLE_RATE}-{MAX_SAMPLE_RATE} Hz."
                )
            if n_frames <= 0:
                raise STTError("Audio clip contains no frames.")

            expected_bytes = n_frames * n_channels * sampwidth
            if expected_bytes > MAX_AUDIO_BYTES or expected_bytes > len(raw):
                raise STTError("Malformed WAV header: declared frame count exceeds actual audio data.")

            frames = wf.readframes(n_frames)
            extra = wf.readframes(1)
    except STTError:
        raise
    except (wave.Error, EOFError, struct.error, OSError):
        raise STTError("Could not read WAV audio (corrupt or unsupported header).") from None

    if len(frames) != expected_bytes or extra:
        raise STTError("Malformed WAV file: declared frame count does not match actual audio data.")

    duration_s = n_frames / float(sample_rate)
    if duration_s < MIN_AUDIO_SECONDS:
        raise STTError(f"Recording is too short ({duration_s:.2f} s; minimum {MIN_AUDIO_SECONDS:.1f} s).")
    if duration_s > limit_s:
        raise STTError(f"Recording is too long ({duration_s:.1f} s; maximum {int(limit_s)} s).")

    pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if n_channels == 2:
        pcm = pcm.reshape(-1, 2).mean(axis=1, dtype=np.float32)

    if sample_rate != TARGET_SAMPLE_RATE:
        target_len = max(1, round(len(pcm) * TARGET_SAMPLE_RATE / float(sample_rate)))
        src_x = np.linspace(0.0, 1.0, num=len(pcm), endpoint=False)
        dst_x = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        pcm = np.interp(dst_x, src_x, pcm).astype(np.float32)

    return np.ascontiguousarray(pcm, dtype=np.float32)


def _load_whisper_model(model_name: str):
    """Load or return the cached CTranslate2 WhisperModel (caller holds `_lock`). Never downloads."""
    global _model_cache
    if _model_cache is not None and _model_cache[0] == model_name:
        return _model_cache[1]
    mdir = _require_model_dir(model_name)
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:
        raise STTError(
            "faster-whisper is not installed. Install it with: pip install faster-whisper"
        ) from e

    # Replace any previously cached model before loading a new one so peak RAM stays low.
    _model_cache = None
    model = WhisperModel(
        str(mdir),
        local_files_only=True,
        device="cpu",
        compute_type="int8",
        cpu_threads=config.STT_THREADS,
    )
    _model_cache = (model_name, model)
    return model


def _unload_when_idle() -> None:
    """(Re)start the countdown to dropping the model. The next recording after that loads it again (~1 s)."""
    global _idle_timer
    if _idle_timer is not None:
        _idle_timer.cancel()
    _idle_timer = threading.Timer(IDLE_SECONDS, _unload_model)
    _idle_timer.daemon = True
    _idle_timer.start()


def _unload_model() -> None:
    global _model_cache
    if not _lock.acquire(blocking=False):       # a transcription is running: it restarts the countdown when it ends
        return
    _model_cache = None
    _lock.release()                             # before the slow part: a recording made now must not find it busy
    gc.collect()
    with contextlib.suppress(Exception):        # glibc keeps freed memory for later; give it back to the system
        ctypes.CDLL(None).malloc_trim(0)


def transcribe(data: bytes, model_name: str | None = None) -> Transcript:
    """Decode WAV bytes in memory and transcribe locally on CPU (int8). Logs metadata only."""
    if not _lock.acquire(blocking=False):
        raise STTError("Transcription already running; please wait a moment and try again.")
    name = config.STT_MODEL
    try:
        name = _validate_model_name(model_name)
        _require_model_dir(name)
        audio = decode_wav(data)
        duration_s = len(audio) / float(TARGET_SAMPLE_RATE)

        model = _load_whisper_model(name)
        t0 = time.monotonic()
        segments_iter, _info = model.transcribe(
            audio,
            language="en",
            beam_size=1,
            temperature=0,
            vad_filter=True,
            condition_on_previous_text=False,
            hotwords=ML_HOTWORDS,
        )
        kept = [
            (getattr(seg, "text", "") or "").strip()
            for seg in segments_iter
            if float(getattr(seg, "no_speech_prob", 0.0) or 0.0) <= NO_SPEECH_PROB_THRESHOLD
        ]
        latency_s = time.monotonic() - t0
        text = " ".join(part for part in kept if part)
        text = " ".join(text.split())
        text, repetition_collapsed = _collapse_repetition(text)

        if not text or _is_silence_hallucination(text):
            raise STTError("Didn't catch that, try again")

        meta = {
            "event": "stt_transcribe",
            "status": "ok",
            "model": name,
            "duration_s": round(duration_s, 3),
            "latency_s": round(latency_s, 3),
            "n_chars": len(text),
        }
        if repetition_collapsed:
            meta["repetition_collapsed"] = True
        log.info(
            "stt transcribe ok model=%s duration_s=%.2f latency_s=%.2f n_chars=%d%s",
            name, duration_s, latency_s, len(text),
            " repetition_collapsed=true" if repetition_collapsed else "",
            extra={"json_fields": meta},
        )
        return Transcript(text=text, duration_s=duration_s, latency_s=latency_s, model=name)
    except STTError as e:
        log.warning(
            "stt transcribe rejected model=%s error_type=%s",
            name, type(e).__name__,
            extra={"json_fields": {
                "event": "stt_transcribe",
                "status": "rejected",
                "model": name,
                "error_type": type(e).__name__,
            }},
        )
        raise
    except Exception as e:
        log.error(
            "stt transcribe error model=%s error_type=%s",
            name, type(e).__name__,
            extra={"json_fields": {
                "event": "stt_transcribe",
                "status": "error",
                "model": name,
                "error_type": type(e).__name__,
            }},
        )
        raise STTError(f"Local transcription failed ({type(e).__name__}).") from e
    finally:
        try:
            if _model_cache is not None:
                _unload_when_idle()
        except Exception as e:                  # e.g. no thread left for the timer: the next use tries again
            log.warning("stt model stays loaded: %s", e)
        finally:
            _lock.release()


def download_model(model_name: str | None = None) -> Path:
    """Explicitly download one pinned Systran faster-whisper model into `STT_MODEL_DIR/<model>` (mode 0700)."""
    name = _validate_model_name(model_name)
    repo_id, revision = PINNED_MODELS[name]
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise STTError(
            "huggingface_hub is required to download Whisper models (install faster-whisper)."
        ) from e

    config.private_dir(config.STT_MODEL_DIR)
    target_dir = config.private_dir(config.STT_MODEL_DIR / name)
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        allow_patterns=list(ALLOW_PATTERNS),
        local_dir=str(target_dir),
    )
    return target_dir


def handle_voice_input(
    audio_bytes: bytes,
    typed_text: str,
    session_state: dict,
    *,
    transcribe_fn=None,
) -> bool:
    """Transcribe an audio submission into `session_state['voice_draft']` without ever sending or persisting audio.
    Returns True on success (draft stored), False on error (`voice_error` stored)."""
    fn = transcribe_fn or transcribe
    typed = (typed_text or "").strip()
    try:
        result = fn(audio_bytes)
    except STTError as e:
        session_state["voice_error"] = str(e)
        if typed:
            session_state["restore_prompt"] = typed
        return False
    except Exception as e:
        session_state["voice_error"] = f"Local transcription failed ({type(e).__name__})."
        if typed:
            session_state["restore_prompt"] = typed
        return False

    draft = f"{typed} {result.text}".strip() if typed else result.text
    session_state["voice_draft"] = draft
    session_state["voice_draft_n"] = int(session_state.get("voice_draft_n", 0)) + 1
    session_state.pop("voice_error", None)
    return True


def is_lab_run_active(db_path: Path | None = None) -> bool:
    """Strictly read-only SQLite check for an active Nightly Lab run (`status = 'running'`).
    Never creates or writes to the DB, never calls `reap_stale_runs`, and never shells out."""
    path = Path(db_path) if db_path is not None else (config.DATA_DIR / "lab.sqlite")
    if not path.is_file():
        return False
    conn: sqlite3.Connection | None = None
    try:
        uri = f"{path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=0.5)
        row = conn.execute("SELECT 1 FROM lab_runs WHERE status = 'running' LIMIT 1").fetchone()
        return row is not None
    except Exception:
        return False
    finally:
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()


def _peak_rss_mb() -> float:
    # Linux ru_maxrss is in KiB
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Residual local speech-to-text (faster-whisper CPU int8).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_dl = sub.add_parser("download", help="Download a pinned Systran faster-whisper model locally")
    p_dl.add_argument("--model", default=config.STT_MODEL, help=f"Model name ({', '.join(PINNED_MODELS)})")

    sub.add_parser("check", help="Check faster-whisper availability and local model paths")

    p_bench = sub.add_parser("bench", help="Benchmark local transcription latency, RTF, and peak RSS on a WAV file")
    p_bench.add_argument("wav_file", help="Path to a local WAV file")
    p_bench.add_argument("--model", default=config.STT_MODEL, help=f"Model name ({', '.join(PINNED_MODELS)})")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "download":
            dest = download_model(args.model)
            repo_id, rev = PINNED_MODELS[_validate_model_name(args.model)]
            print(f"Downloaded {args.model} ({repo_id} @ {rev}) -> {dest}")
            return 0

        if args.cmd == "check":
            pkg_ok = _package_importable()
            cfg_model = config.STT_MODEL
            print(f"STT_ENABLED:   {config.STT_ENABLED}")
            print(f"faster_whisper: {'installed' if pkg_ok else 'NOT installed'}")
            print(f"STT_MODEL:     {cfg_model}")
            print(f"STT_THREADS:   {config.STT_THREADS}")
            print(f"STT_MODEL_DIR: {config.STT_MODEL_DIR}")
            print(f"available():   {available()}")
            for name, (repo_id, rev) in PINNED_MODELS.items():
                mdir = config.STT_MODEL_DIR / name
                status = "ready" if _model_files_present(mdir) else "missing"
                print(f"  - {name:16s} [{status:7s}] {mdir} ({repo_id} @ {rev[:12]})")
            return 0 if available() else 1

        if args.cmd == "bench":
            wav_path = Path(args.wav_file)
            if not wav_path.is_file():
                print(f"Error: WAV file not found: {wav_path}", file=sys.stderr)
                return 2
            raw = wav_path.read_bytes()
            t = transcribe(raw, model_name=args.model)
            rtf = t.latency_s / t.duration_s if t.duration_s > 0 else 0.0
            rss_mb = _peak_rss_mb()
            print(f"Model:     {t.model}")
            print(f"Audio:     {t.duration_s:.2f} s ({wav_path.name})")
            print(f"Latency:   {t.latency_s:.3f} s")
            print(f"RTF:       {rtf:.3f}x")
            print(f"Peak RSS:  {rss_mb:.1f} MB")
            print(f"Chars:     {len(t.text)}")
            print(f"Text:      {t.text}")
            return 0
    except STTError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
