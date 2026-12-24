"""The voice model is dropped after a while without use, and never while a transcription runs."""
import threading
import time
from types import SimpleNamespace

import pytest

from ml_researcher import stt


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setattr(stt, "_model_cache", ("base.en", object()))
    monkeypatch.setattr(stt, "_idle_timer", None)
    yield
    if stt._idle_timer is not None:
        stt._idle_timer.cancel()


def test_idle_model_is_dropped(monkeypatch):
    monkeypatch.setattr(stt, "IDLE_SECONDS", 0.05)
    stt._unload_when_idle()
    end = time.monotonic() + 5
    while stt._model_cache is not None and time.monotonic() < end:
        time.sleep(0.01)
    assert stt._model_cache is None
    assert stt._lock.acquire(blocking=False)
    stt._lock.release()


def test_model_in_use_is_kept():
    with stt._lock:
        stt._unload_model()
        assert stt._model_cache is not None


def test_use_restarts_the_countdown():
    stt._unload_when_idle()
    first = stt._idle_timer
    stt._unload_when_idle()
    assert stt._idle_timer is not first and first.finished.is_set()


def test_a_failed_transcription_restarts_the_countdown_too():
    with pytest.raises(stt.STTError):
        stt.transcribe(b"not a wav", "base.en")
    assert stt._idle_timer is not None and stt._lock.acquire(blocking=False)
    stt._lock.release()


def test_a_timer_that_can_not_start_costs_neither_the_lock_nor_the_transcript(monkeypatch):
    class Model:
        def transcribe(self, audio, **kwargs):
            return [SimpleNamespace(text="flow matching", no_speech_prob=0.0)], None

    class NoThreadsLeft(threading.Timer):
        def start(self):
            raise RuntimeError("can't start new thread")
    monkeypatch.setattr(stt, "_model_cache", ("base.en", Model()))
    monkeypatch.setattr(stt, "_load_whisper_model", lambda name: Model())
    monkeypatch.setattr(stt, "_require_model_dir", lambda name: None)
    monkeypatch.setattr(stt, "decode_wav", lambda data: [0.0] * stt.TARGET_SAMPLE_RATE)
    monkeypatch.setattr(stt.threading, "Timer", NoThreadsLeft)
    for _ in range(2):                                              # the second one would find it "already running"
        assert stt.transcribe(b"wav", "base.en").text == "flow matching"
    assert not stt._lock.locked()
