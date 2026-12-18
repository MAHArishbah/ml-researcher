"""Offline unit, security, privacy, and UI tests for local push-to-talk speech-to-text (`ml_researcher/stt.py`)."""
from __future__ import annotations

import builtins
import io
import json
import logging
import os
import struct
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ml_researcher import config, lab, stt


def _make_wav(
    duration_s: float = 1.0,
    sample_rate: int = 16_000,
    channels: int = 1,
    sampwidth: int = 2,
    freq_hz: float = 440.0,
    amplitude: float = 0.25,
) -> bytes:
    n_frames = round(duration_s * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        t = np.arange(n_frames, dtype=np.float32) / float(sample_rate)
        tone = np.sin(2.0 * np.pi * freq_hz * t) * amplitude
        if sampwidth == 1:
            samples = np.clip((tone * 127.0 + 128.0), 0, 255).astype(np.uint8)
            if channels == 2:
                samples = np.column_stack([samples, samples]).reshape(-1)
            wf.writeframes(samples.tobytes())
        elif sampwidth == 2:
            samples = np.clip(tone * 32767.0, -32768, 32767).astype("<i2")
            if channels == 2:
                # Left = +tone, Right = 0 -> mono mean should be 0.5 * tone
                samples = np.column_stack([samples, np.zeros_like(samples)]).reshape(-1)
            wf.writeframes(samples.tobytes())
        elif sampwidth == 3:
            raw = bytearray()
            for _ in range(n_frames * channels):
                raw.extend(b"\x01\x02\x03")
            wf.writeframes(bytes(raw))
    return buf.getvalue()


def _seed_fake_model_dir(root: Path, model_name: str = "base.en") -> Path:
    mdir = root / model_name
    mdir.mkdir(parents=True, exist_ok=True)
    for fname in ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt"):
        (mdir / fname).write_text("{}", encoding="utf-8")
    return mdir


@pytest.fixture
def stt_env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STT_MODEL_DIR", tmp_path / "whisper_models")
    monkeypatch.setattr(config, "STT_MODEL", "base.en")
    monkeypatch.setattr(config, "STT_THREADS", 4)
    monkeypatch.setattr(config, "STT_MAX_SECONDS", 120.0)
    monkeypatch.setattr(stt, "_model_cache", None)
    return tmp_path


# ------------------------------------------------------------------ decode_wav (Security item C)

def test_decode_wav_valid_mono_stereo_and_resample(stt_env):
    # 1. Valid 16 kHz mono passes
    mono_wav = _make_wav(duration_s=1.0, sample_rate=16_000, channels=1, sampwidth=2)
    arr = stt.decode_wav(mono_wav)
    assert arr.dtype == np.float32
    assert arr.ndim == 1
    assert len(arr) == 16_000
    assert -1.0 <= float(arr.min()) <= float(arr.max()) <= 1.0

    # 2. Stereo is downmixed to mono (right channel is zeros -> peak is half of mono)
    stereo_wav = _make_wav(duration_s=1.0, sample_rate=16_000, channels=2, sampwidth=2)
    arr_st = stt.decode_wav(stereo_wav)
    assert arr_st.dtype == np.float32 and arr_st.ndim == 1 and len(arr_st) == 16_000
    assert float(np.max(np.abs(arr_st))) == pytest.approx(float(np.max(np.abs(arr))) * 0.5, rel=0.02)

    # 3. 44.1 kHz is resampled cleanly to 16 kHz
    wav_44k = _make_wav(duration_s=1.0, sample_rate=44_100, channels=1, sampwidth=2)
    arr_rs = stt.decode_wav(wav_44k)
    assert arr_rs.dtype == np.float32 and arr_rs.ndim == 1
    assert len(arr_rs) == 16_000


def test_decode_wav_rejects_malformed_and_untrusted_inputs(stt_env, monkeypatch):
    # Empty and non-RIFF bytes
    with pytest.raises(stt.STTError, match="empty"):
        stt.decode_wav(b"")
    with pytest.raises(stt.STTError, match="RIFF/WAVE"):
        stt.decode_wav(b"OggS" + b"\x00" * 100)

    # 8-bit and 24-bit WAV rejected
    with pytest.raises(stt.STTError, match="16-bit"):
        stt.decode_wav(_make_wav(duration_s=0.5, sampwidth=1))
    with pytest.raises(stt.STTError, match="16-bit"):
        stt.decode_wav(_make_wav(duration_s=0.5, sampwidth=3))

    # Compressed WAV (format tag = 3 IEEE float / 7 mu-law) rejected
    good = bytearray(_make_wav(duration_s=0.5))
    struct.pack_into("<H", good, 20, 7)  # wFormatTag = WAVE_FORMAT_MULAW
    with pytest.raises(stt.STTError):
        stt.decode_wav(bytes(good))

    # Too short (< 0.3 s) and too long (> STT_MAX_SECONDS) rejected
    with pytest.raises(stt.STTError, match="too short"):
        stt.decode_wav(_make_wav(duration_s=0.1))
    monkeypatch.setattr(config, "STT_MAX_SECONDS", 1.0)
    with pytest.raises(stt.STTError, match="too long"):
        stt.decode_wav(_make_wav(duration_s=1.5))

    # Over byte cap rejected BEFORE parsing
    monkeypatch.setattr(stt, "MAX_AUDIO_BYTES", 1024)
    with pytest.raises(stt.STTError, match="size limit"):
        stt.decode_wav(_make_wav(duration_s=0.5))
    monkeypatch.setattr(stt, "MAX_AUDIO_BYTES", 12 * 1024 * 1024)

    # Lying header claiming more frames than actual data holds (truncated WAV)
    valid = _make_wav(duration_s=1.0)
    truncated = valid[:-1000]  # header still declares 16,000 frames (32,000 bytes), but 1,000 bytes are missing
    with pytest.raises(stt.STTError, match="frame count"):
        stt.decode_wav(truncated)

    # Out-of-range sample rate (4 kHz) rejected
    with pytest.raises(stt.STTError, match="sample rate"):
        stt.decode_wav(_make_wav(duration_s=0.5, sample_rate=4_000))


# ------------------------------------------------------------------ transcribe & privacy logging

def test_transcribe_filters_segments_hallucinations_busy_lock_and_missing_model(stt_env, monkeypatch, caplog):
    wav_bytes = _make_wav(duration_s=1.0)

    # 1. Missing local model raises clear download instructions and NEVER calls snapshot_download
    dl_calls = []
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=lambda **kw: dl_calls.append(kw)),
    )
    with pytest.raises(stt.STTError, match=r"python -m ml_researcher\.stt download --model base\.en"):
        stt.transcribe(wav_bytes)
    assert dl_calls == []

    # 2. Seed model dir and inject fake WhisperModel
    mdir = _seed_fake_model_dir(config.STT_MODEL_DIR, "base.en")
    init_kwargs: list[dict] = []
    transcribe_kwargs: list[dict] = []
    next_segments = [
        SimpleNamespace(text=" Explain LoRA ", no_speech_prob=0.1),
        SimpleNamespace(text=" noise hallucination ", no_speech_prob=0.85),
        SimpleNamespace(text=" and RoPE in PyTorch. ", no_speech_prob=0.2),
    ]

    class FakeWhisperModel:
        def __init__(self, path, **kw):
            init_kwargs.append({"path": path, **kw})

        def transcribe(self, audio, **kw):
            transcribe_kwargs.append({"audio": audio, **kw})
            return iter(next_segments), SimpleNamespace(language="en")

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeWhisperModel))

    # Join non-noise segments, drop no_speech_prob > 0.6, verify exact inference & local_files_only args
    res = stt.transcribe(wav_bytes)
    assert res.text == "Explain LoRA and RoPE in PyTorch."
    assert res.model == "base.en"
    assert res.duration_s == pytest.approx(1.0, abs=0.01)
    assert init_kwargs == [{
        "path": str(mdir),
        "local_files_only": True,
        "device": "cpu",
        "compute_type": "int8",
        "cpu_threads": 4,
    }]
    tk = transcribe_kwargs[0]
    assert isinstance(tk["audio"], np.ndarray) and tk["audio"].dtype == np.float32
    assert tk["language"] == "en"
    assert tk["beam_size"] == 1
    assert tk["temperature"] == 0
    assert tk["vad_filter"] is True
    assert tk["condition_on_previous_text"] is False
    assert tk["hotwords"] == stt.ML_HOTWORDS

    # 3. Silence hallucinations raise "Didn't catch that, try again"
    for bogus in ("Thank you for watching.", "Subtitles by Amara.org", "you"):
        next_segments[:] = [SimpleNamespace(text=bogus, no_speech_prob=0.1)]
        with pytest.raises(stt.STTError, match="Didn't catch that, try again"):
            stt.transcribe(wav_bytes)

    # 4. Busy lock raises immediately without queuing
    assert stt._lock.acquire(blocking=False)
    try:
        with pytest.raises(stt.STTError, match="already running"):
            stt.transcribe(wav_bytes)
    finally:
        stt._lock.release()

    # 5. Privacy logging: transcript text and audio bytes MUST NEVER appear in any log record
    next_segments[:] = [SimpleNamespace(text="secret phrase 42", no_speech_prob=0.05)]
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="ml_researcher.stt"):
        secret_res = stt.transcribe(wav_bytes)
    assert secret_res.text == "secret phrase 42"
    assert caplog.records, "Expected metadata log record from stt.transcribe"
    for rec in caplog.records:
        msg = rec.getMessage()
        jfields = json.dumps(getattr(rec, "json_fields", {}), default=str)
        assert "secret phrase 42" not in msg
        assert "secret phrase 42" not in jfields
        assert "RIFF" not in msg and "RIFF" not in jfields
    ok_rec = caplog.records[-1]
    jf = ok_rec.json_fields
    assert jf["model"] == "base.en" and jf["n_chars"] == len("secret phrase 42")
    assert "duration_s" in jf and "latency_s" in jf


# ------------------------------------------------------------------ download command (Security item B)

def test_download_command_uses_pinned_shas_allow_patterns_and_rejects_unknown(stt_env, monkeypatch, capsys):
    calls: list[dict] = []

    def fake_snapshot_download(**kw):
        calls.append({"telemetry": os.environ.get("HF_HUB_DISABLE_TELEMETRY"), **kw})
        return kw["local_dir"]

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=fake_snapshot_download))
    assert set(stt.PINNED_MODELS) == {"base.en", "small.en"}

    for name, (expected_repo, expected_sha) in stt.PINNED_MODELS.items():
        calls.clear()
        rc = stt.main(["download", "--model", name])
        assert rc == 0
        assert len(calls) == 1
        c = calls[0]
        assert c["repo_id"] == expected_repo
        assert c["revision"] == expected_sha and len(c["revision"]) == 40
        assert tuple(c["allow_patterns"]) == stt.ALLOW_PATTERNS
        assert Path(c["local_dir"]) == config.STT_MODEL_DIR / name
        assert c["telemetry"] == "1"

    # Unknown / free-form repo ID AND removed distil-small.en are rejected everywhere
    calls.clear()
    with pytest.raises(stt.STTError, match="Unknown STT model"):
        stt.download_model("evil-org/arbitrary-whisper")
    with pytest.raises(stt.STTError, match="Unknown STT model"):
        stt.download_model("distil-small.en")
    assert stt.available("distil-small.en") is False
    monkeypatch.setattr(config, "STT_MODEL", "distil-small.en")
    assert stt.available() is False
    capsys.readouterr()
    assert stt.main(["download", "--model", "distil-small.en"]) == 1
    assert "Unknown STT model" in capsys.readouterr().err
    assert stt.main(["download", "--model", "large-v3"]) == 1
    assert calls == []


def test_transcribe_repetition_loop_guard_and_metadata_logging(stt_env, monkeypatch, caplog):
    wav_bytes = _make_wav(duration_s=1.0)
    _seed_fake_model_dir(config.STT_MODEL_DIR, "base.en")
    next_segments: list = []

    class FakeWhisperModel:
        def __init__(self, path, **kw):
            pass

        def transcribe(self, audio, **kw):
            return iter(next_segments), SimpleNamespace(language="en")

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeWhisperModel))

    # 1a. Contiguous benchmark loop: "full fine tuning for a" repeats 4x + trailing "full fine tuning"
    #     (pattern A+B repeated 4x + A -> collapses cleanly to prefix + A, >= 3 words, logs repetition_collapsed=True).
    bench_loop = (
        "How does Laura Fine Tuning compare to "
        "full fine tuning for a full fine tuning for a full fine tuning for a full fine tuning for a "
        "full fine tuning"
    )
    next_segments[:] = [SimpleNamespace(text=bench_loop, no_speech_prob=0.05)]
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="ml_researcher.stt"):
        res = stt.transcribe(wav_bytes)
    assert res.text == "How does Laura Fine Tuning compare to full fine tuning"
    assert caplog.records
    rec = caplog.records[-1]
    jf = rec.json_fields
    assert jf["repetition_collapsed"] is True
    assert "Laura" not in rec.getMessage() and "Laura" not in json.dumps(jf)
    assert "fine tuning" not in rec.getMessage() and "fine tuning" not in json.dumps(jf)

    # 1b. Real messy scattered benchmark output (from bench_ml_10s.wav with distil-small.en):
    #     scattered repeats cut where the second occurrence starts rather than leaving orphan loop words behind.
    real_messy = (
        "Compare Laura, fine-tuning, and rotary position embedings, embedings, in a pie, and rotary-on, "
        "embeddings, embeddings, embeddings, embeddings, embeddings, embeddings, embeddings, embeddings, embeddings, "
        "and rotary, and rotary, embeddings, and rotary, and rotary, embeddings, and rotary, embeddings, "
        "and rotary, and rotary, and rotary, and rotary, and rotary, imbed, imbed, and rotary, and rotary, "
        "imbed, imbed, and rotary, and rotary, and rotary, and rotary, imbed, imbed, imbed, and rotary, "
        "imbed, and rotary, and rotary, and rotary, imbed, and rotary, and rotary, and rotary, in-inid, "
        "and rotary, in-imed, in-imed, and rotary, and rotary,"
    )
    next_segments[:] = [SimpleNamespace(text=real_messy, no_speech_prob=0.05)]
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="ml_researcher.stt"):
        res_messy = stt.transcribe(wav_bytes)
    assert res_messy.text.startswith("Compare Laura, fine-tuning, and rotary position")
    assert "imbed" not in res_messy.text and "in-inid" not in res_messy.text and "in-imed" not in res_messy.text
    assert len(res_messy.text.split()) < 20
    assert caplog.records[-1].json_fields["repetition_collapsed"] is True

    # 1c. Scattered repeats with varied connectors cut cleanly at the second occurrence (no leftover connectors)
    scattered = (
        "How does Laura Fine Tuning compare to full fine tuning for a full fine tuning in a "
        "full fine tuning for a full fine tuning of full fine tuning"
    )
    next_segments[:] = [SimpleNamespace(text=scattered, no_speech_prob=0.05)]
    res_scat = stt.transcribe(wav_bytes)
    assert res_scat.text == "How does Laura Fine Tuning compare to full fine tuning for a"
    assert "in a" not in res_scat.text and "of" not in res_scat.text

    # 2. Normal sentence with legitimate repeated word is NOT changed (and no repetition_collapsed flag)
    normal = "This gives very very good results on CIFAR-10."
    next_segments[:] = [SimpleNamespace(text=normal, no_speech_prob=0.05)]
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="ml_researcher.stt"):
        res_ok = stt.transcribe(wav_bytes)
    assert res_ok.text == normal
    assert "repetition_collapsed" not in caplog.records[-1].json_fields

    # 3. Pure repetition of one short 2-word phrase leaves < 3 words after collapse -> raises
    pure_loop = "fine tuning fine tuning fine tuning fine tuning fine tuning"
    next_segments[:] = [SimpleNamespace(text=pure_loop, no_speech_prob=0.05)]
    with pytest.raises(stt.STTError, match="Didn't catch that, try again"):
        stt.transcribe(wav_bytes)


# ------------------------------------------------------------------ Lab active notice (Security item D)

def test_lab_run_active_notice_is_strictly_readonly_and_never_reaps(tmp_path, monkeypatch):
    monkeypatch.setattr(
        lab, "reap_stale_runs",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("STT must never call reap_stale_runs")),
    )

    # 1. Missing DB returns False without creating the file
    missing_db = tmp_path / "missing_lab.sqlite"
    assert stt.is_lab_run_active(missing_db) is False
    assert not missing_db.exists()

    # 2. Temp WAL-mode lab DB with no running rows -> False
    db_path = tmp_path / "lab.sqlite"
    conn = lab.connect(db_path)
    run = lab.create_run(conn, {"max_papers": 1})  # status = 'queued'
    assert stt.is_lab_run_active(db_path) is False

    # 3. With a 'running' row -> True, and DB is never modified (works even when read-only 0o444)
    conn.execute("UPDATE lab_runs SET status = 'running' WHERE id = ?", (run["id"],))
    conn.commit()
    conn.close()
    mtime_before = db_path.stat().st_mtime_ns
    db_path.chmod(0o444)
    try:
        assert stt.is_lab_run_active(db_path) is True
        assert db_path.stat().st_mtime_ns == mtime_before
    finally:
        db_path.chmod(0o644)

    # 4. Corrupt DB file -> returns False cleanly without raising
    bad_db = tmp_path / "corrupt.sqlite"
    bad_db.write_bytes(b"not a sqlite database")
    assert stt.is_lab_run_active(bad_db) is False


# ------------------------------------------------------------------ UI & missing faster_whisper tests

def test_voice_handler_stores_draft_and_never_sends_automatically(stt_env):
    state: dict = {}
    graph_called = []

    def fake_transcribe(raw: bytes) -> stt.Transcript:
        assert raw == b"fake-wav-bytes"
        return stt.Transcript(text="explain flash attention", duration_s=2.0, latency_s=0.4, model="base.en")

    # Voice-only submission -> sets voice_draft, leaves no audio bytes in state
    assert stt.handle_voice_input(b"fake-wav-bytes", "", state, transcribe_fn=fake_transcribe) is True
    assert state["voice_draft"] == "explain flash attention"
    assert all(not isinstance(v, (bytes, bytearray)) for v in state.values())
    assert graph_called == []

    # Typed text + audio -> "typed transcript"
    assert stt.handle_voice_input(b"fake-wav-bytes", "Compare with SDPA:", state, transcribe_fn=fake_transcribe) is True
    assert state["voice_draft"] == "Compare with SDPA: explain flash attention"

    # Error -> stores clean voice_error, preserves typed text in restore_prompt, does not overwrite draft
    err_state: dict = {}

    def failing_transcribe(_raw: bytes):
        raise stt.STTError("Didn't catch that, try again")

    assert stt.handle_voice_input(b"bad", "my typed text", err_state, transcribe_fn=failing_transcribe) is False
    assert err_state["voice_error"] == "Didn't catch that, try again"
    assert err_state["restore_prompt"] == "my typed text"
    assert "voice_draft" not in err_state


def test_without_faster_whisper_installed_available_is_false_and_ui_renders(stt_env, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    import app_pages.shared as shared
    from ml_researcher import memory, vectordb

    # Simulate faster_whisper not installed
    orig_find_spec = stt.importlib.util.find_spec
    monkeypatch.setattr(
        stt.importlib.util, "find_spec",
        lambda name, *a, **kw: None if name == "faster_whisper" else orig_find_spec(name, *a, **kw),
    )
    orig_import = builtins.__import__

    def blocked_import(name, *a, **kw):
        if name == "faster_whisper" or name.startswith("faster_whisper."):
            raise ImportError("No module named 'faster_whisper'")
        return orig_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    assert stt.available() is False

    # Render app_pages/researcher.py with STT off AND with STT on (missing package) -> no exceptions
    db_path = tmp_path / "ui_stt.sqlite"
    monkeypatch.setattr(shared, "CHECKPOINT_DB", db_path)
    shared.backend.clear()
    monkeypatch.setattr(vectordb, "count", lambda: 5)
    monkeypatch.setattr(vectordb, "indexed_files", lambda: {})
    monkeypatch.setattr(memory, "profile", lambda: {})
    monkeypatch.setattr(memory, "all_memories", lambda: [])

    page = Path(__file__).resolve().parent.parent / "app_pages" / "researcher.py"
    try:
        monkeypatch.setattr(config, "STT_ENABLED", False)
        at_off = AppTest.from_file(page, default_timeout=30).run()
        assert not at_off.exception
        assert not any("Lab run in progress" in c.value for c in at_off.caption)
        assert not any("Voice input unavailable" in c.value for c in at_off.caption)

        monkeypatch.setattr(config, "STT_ENABLED", True)
        at_missing = AppTest.from_file(page, default_timeout=30).run()
        assert not at_missing.exception
        assert any("download --model base.en" in c.value for c in at_missing.caption)

        # Removed/unknown model (e.g. distil-small.en) also shows the unavailable caption
        monkeypatch.setattr(config, "STT_MODEL", "distil-small.en")
        at_unknown = AppTest.from_file(page, default_timeout=30).run()
        assert not at_unknown.exception
        assert any("Voice input unavailable" in c.value for c in at_unknown.caption)
    finally:
        shared.backend.clear()


def test_researcher_ui_voice_draft_review_discard_and_lab_notice(stt_env, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    import app_pages.shared as shared
    from ml_researcher import memory, runner, vectordb

    db_path = tmp_path / "ui_stt_draft.sqlite"
    monkeypatch.setattr(shared, "CHECKPOINT_DB", db_path)
    shared.backend.clear()
    monkeypatch.setattr(vectordb, "count", lambda: 5)
    monkeypatch.setattr(vectordb, "indexed_files", lambda: {})
    monkeypatch.setattr(memory, "profile", lambda: {})
    monkeypatch.setattr(memory, "all_memories", lambda: [])
    monkeypatch.setattr(config, "STT_ENABLED", True)
    monkeypatch.setattr(stt, "available", lambda model_name=None: True)
    monkeypatch.setattr(stt, "is_lab_run_active", lambda db_path=None: True)

    run_calls = []
    monkeypatch.setattr(runner, "run_turn", lambda *a, **kw: run_calls.append((a, kw)))

    page = Path(__file__).resolve().parent.parent / "app_pages" / "researcher.py"
    try:
        at = AppTest.from_file(page, default_timeout=30)
        at.session_state["voice_draft"] = "Explain KL divergence in VAEs"
        at.session_state["voice_draft_n"] = 1
        at.run()
        assert not at.exception
        # Lab notice appears while Lab run is active
        assert any("Lab run in progress, transcription may be slower." in c.value for c in at.caption)
        # Editable transcript area + Send/Discard buttons appear, and NOTHING was sent automatically
        assert any("Voice transcript: edit, then Send" in ta.label for ta in at.text_area)
        assert run_calls == []

        # Clicking Discard clears the draft without running a turn
        at = at.button(key="voice_discard").click().run()
        assert not at.exception
        assert "voice_draft" not in at.session_state
        assert run_calls == []
    finally:
        shared.backend.clear()
