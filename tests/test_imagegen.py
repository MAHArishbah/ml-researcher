"""Tests for AI illustrations (`/imagine`): security invariants 1-9, pacing, daily cap concurrency,
untrusted image byte validation, path safety, conversation cleanup, PDF export, and Researcher UI."""
from __future__ import annotations

import ast
import io
import json
import logging
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import pymupdf
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from PIL import Image, PngImagePlugin

from ml_researcher import config, conversations, export, graph, imagegen, llm, runner

ROOT = Path(__file__).resolve().parent.parent


def _img_bytes(fmt: str = "PNG", size: tuple[int, int] = (64, 48), color: str = "navy",
               png_text: dict[str, str] | None = None, trailing: bytes = b"") -> bytes:
    mode = "RGBA" if fmt == "PNG" else "RGB"
    im = Image.new(mode, size, color)
    buf = io.BytesIO()
    if fmt == "PNG" and png_text:
        info = PngImagePlugin.PngInfo()
        for k, v in png_text.items():
            info.add_text(k, v)
        im.save(buf, format="PNG", pnginfo=info)
    else:
        im.save(buf, format=fmt)
    return buf.getvalue() + trailing


def _fake_resp(images: list[tuple[bytes, str]], texts: list[str] | None = None, finish_reason: str = "STOP"):
    parts = []
    for raw, mime in images:
        parts.append(types.SimpleNamespace(inline_data=types.SimpleNamespace(data=raw, mime_type=mime), text=None))
    for t in (texts or []):
        parts.append(types.SimpleNamespace(inline_data=None, text=t, thought=False))
    cand = types.SimpleNamespace(
        finish_reason=finish_reason,
        content=types.SimpleNamespace(parts=parts),
    )
    return types.SimpleNamespace(candidates=[cand])


class _FakeImageClient:
    def __init__(self, outcomes: list):
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []
        self.models = self

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        nxt = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


class _HTTPStatusErr(Exception):
    def __init__(self, code: int, msg: str = "err"):
        super().__init__(msg)
        self.code = code


@pytest.fixture
def img_env(tmp_path, monkeypatch):
    gen_dir = tmp_path / "generated"
    usage = tmp_path / "imagegen_usage.json"
    monkeypatch.setattr(imagegen, "GENERATED_DIR", gen_dir)
    monkeypatch.setattr(imagegen, "USAGE_FILE", usage)
    monkeypatch.setattr(imagegen, "RETRY_WAIT_S", 0.0)
    monkeypatch.setattr(imagegen, "_client", None)
    monkeypatch.setattr(config, "IMAGE_GEN", True)
    monkeypatch.setattr(config, "IMAGE_MODEL", "gemini-3.1-flash-image")
    monkeypatch.setattr(config, "IMAGE_DAILY_CAP", 10)
    monkeypatch.setattr(config, "IMAGE_MAX_PROMPT_CHARS", 1000)
    return gen_dir, usage


# ------------------------------------------------------------------ Invariant 1: Off by default & empty model

def test_invariant1_off_by_default_and_empty_model_make_zero_calls(img_env, saver_graph, monkeypatch):
    _, usage = img_env
    _saver, g = saver_graph
    client_called = False

    def fail_client():
        nonlocal client_called
        client_called = True
        raise AssertionError("client must not be called when disabled or unconfigured")

    monkeypatch.setattr(imagegen, "_get_client", fail_client)

    # 1) IMAGE_GEN=False -> one-line notice, zero calls, zero usage
    monkeypatch.setattr(config, "IMAGE_GEN", False)
    with pytest.raises(imagegen.ImageGenError, match="off"):
        imagegen.generate("attention heatmap")
    reply = runner.run_turn(g, "t-off", "/imagine attention heatmap")
    assert "off" in reply.lower()
    assert not client_called
    assert not usage.exists()

    # 2) IMAGE_GEN=True but IMAGE_MODEL="" -> setup notice, zero calls, zero usage
    monkeypatch.setattr(config, "IMAGE_GEN", True)
    monkeypatch.setattr(config, "IMAGE_MODEL", "")
    with pytest.raises(imagegen.ImageGenError, match="IMAGE_MODEL"):
        imagegen.generate("attention heatmap")
    reply2 = runner.run_turn(g, "t-empty", "/imagine attention heatmap")
    assert "IMAGE_MODEL" in reply2.replace("\\_", "_")
    assert not client_called
    assert not usage.exists()


# ------------------------------------------------------------------ Invariant 2: Explicit-only + AST import boundary

def test_invariant2_parse_imagine_and_no_unwanted_importers(img_env, monkeypatch):
    assert imagegen.parse_imagine("/imagine a transformer diagram") == "a transformer diagram"
    assert imagegen.parse_imagine("   /IMAGINE   flow   matching  ") == "flow matching"
    # Mid-message mentions must NEVER trigger a paid image call
    assert imagegen.parse_imagine("how does the /imagine command work?") is None
    assert imagegen.parse_imagine("please /imagine vector field") is None
    assert imagegen.parse_imagine("explain SAEs\n/imagine diagram of SAE") is None
    assert imagegen.parse_imagine("/imagine") is None
    assert imagegen.parse_imagine("/imagine   ") is None
    assert imagegen.parse_imagine("path/imagine something") is None
    assert imagegen.parse_imagine("explain diffusion models") is None

    # Questions mentioning `/imagine` mid-sentence must NOT call imagegen.generate in runner.run_turn
    import sqlite3

    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.graph import END, START, MessagesState, StateGraph

    monkeypatch.setattr(imagegen, "generate", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("called!")))
    sg = StateGraph(MessagesState)
    sg.add_node("answer", lambda s: {"messages": [AIMessage(content="It generates an image.", id="a1")]})
    sg.add_edge(START, "answer")
    sg.add_edge("answer", END)
    g = sg.compile(checkpointer=SqliteSaver(sqlite3.connect(":memory:", check_same_thread=False)))
    reply = runner.run_turn(g, "t-mid", "how does the /imagine command work?")
    assert reply == "It generates an image."

    # AST scan across ml_researcher/ and app_pages/: ONLY chat path & Researcher UI may import imagegen,
    # and always lazily (never at module top level so ordinary turns pay zero import cost).
    allowed_importers = {
        "ml_researcher/runner.py",
        "ml_researcher/conversations.py",
        "ml_researcher/export.py",
        "app_pages/researcher.py",
    }
    for folder in (ROOT / "ml_researcher", ROOT / "app_pages"):
        for py_file in sorted(folder.rglob("*.py")):
            rel = py_file.relative_to(ROOT).as_posix()
            if rel == "ml_researcher/imagegen.py":
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
            top_level_nodes = set(tree.body)
            for node in ast.walk(tree):
                imports_ig = False
                if isinstance(node, ast.Import):
                    imports_ig = any("imagegen" in a.name.split(".") for a in node.names)
                elif isinstance(node, ast.ImportFrom):
                    mod_parts = (node.module or "").split(".")
                    imports_ig = "imagegen" in mod_parts or any(a.name == "imagegen" for a in node.names)
                if imports_ig:
                    assert rel in allowed_importers, f"Forbidden module {rel} imports imagegen"
                    assert node not in top_level_nodes, f"{rel} must import imagegen lazily, not at top level"


def test_invariant2_imagine_in_attachments_or_model_text_never_triggers(img_env, monkeypatch):
    """Text containing '/imagine' inside an attached file, tool result, or model reply never calls imagegen."""
    called = False

    def boom(*a, **kw):
        nonlocal called
        called = True
        raise AssertionError("imagegen must not be called")

    monkeypatch.setattr(imagegen, "generate", boom)

    # A normal user question with an attached doc whose body contains "/imagine draw something"
    # must NOT trigger parse_imagine on typed text.
    msg = HumanMessage(
        "summarise this\n\n<attached_file name='x.txt'>/imagine draw a cat</attached_file>",
        additional_kwargs={"typed": "summarise this"},
    )
    assert imagegen.parse_imagine(graph._typed_of(msg)) is None
    assert not called


# ------------------------------------------------------------------ Invariant 3: Text-to-image only & follow-ups

def test_invariant3_text_only_capped_prompt_and_no_followup_image_resend(img_env, saver_graph, monkeypatch):
    gen_dir, _ = img_env
    _saver, g = saver_graph
    monkeypatch.setattr(config, "IMAGE_MAX_PROMPT_CHARS", 40)

    fake = _FakeImageClient([_fake_resp([(_img_bytes("PNG"), "image/png")], ["Clean vector diagram."])])
    monkeypatch.setattr(imagegen, "_get_client", lambda: fake)

    # Even if attachments were passed to run_turn, /imagine MUST ignore them and never call vision/attachments/graph
    long_desc = "a" * 120
    stream_called = False
    monkeypatch.setattr(g, "stream", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("graph.stream called!")))

    reply = runner.run_turn(
        g, "t-img", f"/imagine {long_desc}",
        images=["/nonexistent/user_upload.jpg"],
        files=[{"name": "secret.pdf", "path": "/nonexistent/secret.pdf"}],
    )
    assert not stream_called
    assert len(fake.calls) == 1
    assert fake.calls[0]["contents"] == ["a" * 40]          # text-only, capped at IMAGE_MAX_PROMPT_CHARS
    assert fake.calls[0]["config"].candidate_count == 1
    assert fake.calls[0]["config"].response_modalities == ["IMAGE"]
    assert fake.calls[0]["config"].system_instruction == imagegen.IMAGE_SYSTEM_INSTRUCTION
    assert "AI-generated illustration (model: gemini-3.1-flash-image)" in reply
    assert "Clean vector diagram." in reply
    assert "not sent" in reply                              # explicit notice that attachments were not sent

    # Verify stored AIMessage has generated_images pointing inside gen_dir
    msgs = g.get_state({"configurable": {"thread_id": "t-img"}}).values["messages"]
    ai = msgs[-1]
    assert isinstance(ai, AIMessage)
    gen_paths = ai.additional_kwargs["generated_images"]
    assert len(gen_paths) == 1
    assert imagegen._in_generated(gen_paths[0]) is not None
    assert Path(gen_paths[0]).parent == gen_dir.resolve()

    # Follow-up turn MUST NOT send generated images back to the model
    followup_state = {"messages": [*msgs, HumanMessage("what does the diagram show?")]}
    assert graph._image_blocks(followup_state) == []


# ------------------------------------------------------------------ Dedicated timeout, 504, error sanitization, Stop

def test_image_timeout_and_504_not_retried(img_env, monkeypatch):
    """_get_client uses IMAGE_TIMEOUT (default 180 s) with retry_attempts=1; HTTP 504 is never retried."""
    captured: dict = {}

    def fake_genai_client(*, timeout, retry_attempts):
        captured["timeout"] = timeout
        captured["retry_attempts"] = retry_attempts
        return object()

    monkeypatch.setattr(llm, "genai_client", fake_genai_client)
    monkeypatch.setattr(imagegen, "_client", None)
    assert config.IMAGE_TIMEOUT >= 180.0
    imagegen._get_client()
    assert captured == {"timeout": config.IMAGE_TIMEOUT, "retry_attempts": 1}

    fake_504 = _FakeImageClient([_HTTPStatusErr(504, "projects/secret-123 gateway timeout")])
    monkeypatch.setattr(imagegen, "_get_client", lambda: fake_504)
    with pytest.raises(imagegen.ImageGenError, match=r"timed out.*504") as exc_info:
        imagegen.generate("slow diagram")
    assert len(fake_504.calls) == 1                         # never retry 504 (could double-bill)
    assert "secret-123" not in str(exc_info.value)


def test_error_sanitization_never_leaks_provider_details_or_html(img_env, saver_graph, monkeypatch):
    """Raw Google errors (project IDs, internal details, HTML/Markdown) never appear in chat."""
    _saver, g = saver_graph
    leaky = "projects/my-secret-proj-42/locations/global <script>alert(1)</script> [x](https://evil.example)"
    for err in (_HTTPStatusErr(500, leaky), _HTTPStatusErr(403, leaky), RuntimeError(leaky)):
        monkeypatch.setattr(imagegen, "_get_client", lambda e=err: _FakeImageClient([e]))
        reply = runner.run_turn(g, "t-err", "/imagine test error sanitization")
        assert "my-secret-proj-42" not in reply
        assert "<script>" not in reply
        assert "evil.example" not in reply


def test_stop_button_cancels_before_slot_during_retry_and_in_flight(img_env, saver_graph, monkeypatch):
    """Stop cancels before slot reservation (0 slots, 0 calls), during 429 retry wait, and while in flight."""
    import threading

    _, usage = img_env
    _saver, g = saver_graph

    # 1) Stop already pressed -> TurnCancelled, 0 calls, 0 slots used
    called = False
    monkeypatch.setattr(imagegen, "_get_client", lambda: (_ for _ in ()).throw(AssertionError("called after stop")))
    with pytest.raises(runner.TurnCancelled):
        runner.run_turn(g, "t-stop0", "/imagine cancelled early", should_stop=lambda: True)
    assert not called and not usage.exists()

    # 2) Stop pressed during the 429 retry wait -> exits promptly without a 2nd attempt
    monkeypatch.setattr(imagegen, "RETRY_WAIT_S", 5.0)
    stop_flag = False

    class _CancelOnRetryClient:
        def __init__(self):
            self.calls = 0
            self.models = self

        def generate_content(self, **kw):
            nonlocal stop_flag
            self.calls += 1
            stop_flag = True
            raise _HTTPStatusErr(429, "rate limited")

    c_retry = _CancelOnRetryClient()
    monkeypatch.setattr(imagegen, "_get_client", lambda: c_retry)
    t0 = time.monotonic()
    with pytest.raises(imagegen.ImageGenCancelled):
        imagegen.generate("retry cancel", should_stop=lambda: stop_flag)
    assert c_retry.calls == 1
    assert time.monotonic() - t0 < 2.0

    # 3) Stop pressed while generate_content is in flight -> exits promptly without hanging
    unblock = threading.Event()
    started = threading.Event()
    stop_in_flight = threading.Event()

    class _SlowClient:
        def __init__(self):
            self.models = self

        def generate_content(self, **kw):
            started.set()
            unblock.wait(5.0)
            return _fake_resp([(_img_bytes("PNG"), "image/png")])

    monkeypatch.setattr(imagegen, "_get_client", lambda: _SlowClient())

    def _trigger_stop():
        started.wait(2.0)
        stop_in_flight.set()

    threading.Thread(target=_trigger_stop, daemon=True).start()
    t1 = time.monotonic()
    try:
        with pytest.raises(runner.TurnCancelled):
            runner.run_turn(g, "t-stop-flight", "/imagine slow call", should_stop=stop_in_flight.is_set)
        assert time.monotonic() - t1 < 2.0
    finally:
        unblock.set()


# ------------------------------------------------------------------ Invariant 4: Pacer hook, <=1 retry & concurrent cap

_CONCURRENT_RESERVE_SCRIPT = """
import json, sys, time
from pathlib import Path
from ml_researcher import imagegen
imagegen.USAGE_FILE = Path(sys.argv[1])
day, cap, go_at = sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
wait = go_at - time.time()
if wait > 0:
    time.sleep(wait)
ok, count = imagegen._reserve_daily_slot(day, cap)
print(json.dumps([ok, count]))
"""


def test_invariant4_shared_pacer_hook_retry_policy_and_cross_process_cap(img_env, monkeypatch):
    _, usage = img_env
    monkeypatch.setattr(config, "PROJECT", "test-proj")

    # 1) llm.genai_client wires llm._pace_request into httpx event_hooks and sets retry_attempts=1
    client = llm.genai_client(retry_attempts=1)
    hx = client._api_client._httpx_client
    assert llm._pace_request in hx.event_hooks["request"]
    assert client._api_client._http_options.retry_options.attempts == 1

    # 2) 429 retries ONCE and succeeds on attempt 2
    fake_retry_ok = _FakeImageClient([
        _HTTPStatusErr(429, "rate limited"),
        _fake_resp([(_img_bytes("PNG"), "image/png")], ["ok"]),
    ])
    monkeypatch.setattr(imagegen, "_get_client", lambda: fake_retry_ok)
    res = imagegen.generate("first retry test")
    assert Path(res["path"]).is_file() and len(fake_retry_ok.calls) == 2

    # 3) Persistent 503 makes at most 2 calls (1 retry), never 3
    fake_503 = _FakeImageClient([_HTTPStatusErr(503), _HTTPStatusErr(503), _HTTPStatusErr(503)])
    monkeypatch.setattr(imagegen, "_get_client", lambda: fake_503)
    with pytest.raises(imagegen.ImageGenError, match=r"503"):
        imagegen.generate("503 test")
    assert len(fake_503.calls) == 2

    # 4) Non-retryable 400 makes ONLY 1 call (0 retries)
    fake_400 = _FakeImageClient([_HTTPStatusErr(400), _fake_resp([(_img_bytes("PNG"), "image/png")])])
    monkeypatch.setattr(imagegen, "_get_client", lambda: fake_400)
    with pytest.raises(imagegen.ImageGenError, match=r"400"):
        imagegen.generate("400 test")
    assert len(fake_400.calls) == 1

    # 5) Safety refusal makes ONLY 1 call and raises declined message (slot is NOT refunded)
    fake_safety = _FakeImageClient([_fake_resp([], [], finish_reason="SAFETY")])
    monkeypatch.setattr(imagegen, "_get_client", lambda: fake_safety)
    with pytest.raises(imagegen.ImageGenError, match="declined this request"):
        imagegen.generate("blocked prompt")
    assert len(fake_safety.calls) == 1

    # 6) Setup failure BEFORE request leaves machine DOES refund the slot
    before_count = json.loads(usage.read_text())[imagegen._today_key()]
    monkeypatch.setattr(imagegen, "_get_client", lambda: (_ for _ in ()).throw(RuntimeError("no project")))
    with pytest.raises(imagegen.ImageGenError, match="unavailable"):
        imagegen.generate("setup error")
    assert json.loads(usage.read_text())[imagegen._today_key()] == before_count

    # 7) Cross-process concurrent reservation right at the cap (1 slot left, 2 OS processes racing)
    day = imagegen._today_key()
    usage.write_text(json.dumps({day: 2}), encoding="utf-8")
    go_at = str(time.time() + 0.5)
    cmd = [sys.executable, "-c", _CONCURRENT_RESERVE_SCRIPT, str(usage), day, "3", go_at]
    env = {**os.environ, "LOG_TO_GCP": "false"}
    p1 = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(ROOT), env=env)
    p2 = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(ROOT), env=env)
    out1, err1 = p1.communicate(timeout=45)
    out2, err2 = p2.communicate(timeout=45)
    assert p1.returncode == 0, err1
    assert p2.returncode == 0, err2
    results = [json.loads(out1.strip().splitlines()[-1]), json.loads(out2.strip().splitlines()[-1])]
    assert sorted(r[0] for r in results) == [False, True]
    assert json.loads(usage.read_text())[day] == 3

    # 8) Once at cap, generate() refuses with exact message and makes zero calls
    monkeypatch.setattr(config, "IMAGE_DAILY_CAP", 3)
    monkeypatch.setattr(imagegen, "_get_client", lambda: (_ for _ in ()).throw(AssertionError("called past cap")))
    with pytest.raises(imagegen.ImageGenError, match=r"Daily image limit \(3\) reached; it resets at midnight"):
        imagegen.generate("one too many")


# ------------------------------------------------------------------ Invariant 5: Untrusted returned image validation

def test_invariant5_image_validation_formats_bombs_and_metadata_stripping(img_env, monkeypatch):
    gen_dir, _ = img_env
    monkeypatch.setattr(config, "IMAGE_DAILY_CAP", 50)

    # Valid PNG, JPEG, WEBP all save as fresh PNGs
    for fmt, mime in (("PNG", "image/png"), ("JPEG", "image/jpeg"), ("WEBP", "image/webp")):
        fake = _FakeImageClient([_fake_resp([(_img_bytes(fmt), mime)])])
        monkeypatch.setattr(imagegen, "_get_client", lambda f=fake: f)
        res = imagegen.generate(f"draw {fmt}")
        p = Path(res["path"])
        assert p.parent == gen_dir.resolve() and p.suffix == ".png"
        with Image.open(p) as im:
            assert im.format == "PNG" and im.size == (64, 48)

    # PNG with metadata chunk + trailing junk is cleaned on re-encode
    dirty_png = _img_bytes("PNG", png_text={"SecretMeta": "EXFIL_MARKER"}, trailing=b"TRAILING_JUNK_BYTES")
    assert b"EXFIL_MARKER" in dirty_png and b"TRAILING_JUNK_BYTES" in dirty_png
    monkeypatch.setattr(imagegen, "_get_client", lambda: _FakeImageClient([_fake_resp([(dirty_png, "image/png")])]))
    clean_path = Path(imagegen.generate("clean metadata")["path"])
    saved_bytes = clean_path.read_bytes()
    assert b"EXFIL_MARKER" not in saved_bytes
    assert b"TRAILING_JUNK_BYTES" not in saved_bytes

    # Non-image bytes refused
    fake_non_img = _FakeImageClient([_fake_resp([(b"<html>hi</html>", "image/png")])])
    monkeypatch.setattr(imagegen, "_get_client", lambda: fake_non_img)
    with pytest.raises(imagegen.ImageGenError, match="could not be decoded"):
        imagegen.generate("not an image")

    # Wrong MIME type refused
    fake_svg = _FakeImageClient([_fake_resp([(b"<svg/>", "image/svg+xml")])])
    monkeypatch.setattr(imagegen, "_get_client", lambda: fake_svg)
    with pytest.raises(imagegen.ImageGenError, match="Unsupported image type"):
        imagegen.generate("svg")

    # Multiple final images refused, while intermediate thought draft images (part.thought=True) are skipped
    png = _img_bytes("PNG")
    fake_multi = _FakeImageClient([_fake_resp([(png, "image/png"), (png, "image/png")])])
    monkeypatch.setattr(imagegen, "_get_client", lambda: fake_multi)
    with pytest.raises(imagegen.ImageGenError, match="multiple images"):
        imagegen.generate("two images")

    draft_png = _img_bytes("PNG", color="gray")
    final_png = _img_bytes("PNG", color="green")
    thought_resp = types.SimpleNamespace(candidates=[types.SimpleNamespace(
        finish_reason="STOP",
        content=types.SimpleNamespace(parts=[
            types.SimpleNamespace(inline_data=None, text="Planning layout...", thought=True),
            types.SimpleNamespace(
                inline_data=types.SimpleNamespace(data=draft_png, mime_type="image/png"),
                text=None, thought=True,
            ),
            types.SimpleNamespace(
                inline_data=types.SimpleNamespace(data=final_png, mime_type="image/png"),
                text=None, thought=False,
            ),
            types.SimpleNamespace(inline_data=None, text="Final caption.", thought=False),
        ]),
    )])
    monkeypatch.setattr(imagegen, "_get_client", lambda: _FakeImageClient([thought_resp]))
    res_thought = imagegen.generate("pro image with thought drafts")
    assert res_thought["caption"] == "Final caption."
    with Image.open(res_thought["path"]) as im_final:
        assert im_final.getpixel((0, 0))[:3] == (0, 128, 0)         # saved final green image, not gray draft

    # Oversized bytes (>15 MB) refused
    oversized = b"\x89PNG" + b"0" * (imagegen.MAX_IMAGE_BYTES + 1)
    monkeypatch.setattr(imagegen, "_get_client", lambda: _FakeImageClient([_fake_resp([(oversized, "image/png")])]))
    with pytest.raises(imagegen.ImageGenError, match="15 MB"):
        imagegen.generate("too big bytes")

    # Oversized pixels (4097 x 10) refused
    wide_png = _img_bytes("PNG", size=(4097, 10))
    monkeypatch.setattr(imagegen, "_get_client", lambda: _FakeImageClient([_fake_resp([(wide_png, "image/png")])]))
    with pytest.raises(imagegen.ImageGenError, match="exceed 4096x4096"):
        imagegen.generate("too wide")

    # Decompression bomb (pixel count > MAX_IMAGE_PIXELS) refused
    monkeypatch.setattr(imagegen, "MAX_IMAGE_PIXELS", 100)
    fake_bomb = _FakeImageClient([_fake_resp([(_img_bytes("PNG", size=(32, 32)), "image/png")])])
    monkeypatch.setattr(imagegen, "_get_client", lambda: fake_bomb)
    with pytest.raises(imagegen.ImageGenError, match=r"decompression-bomb|exceed"):
        imagegen.generate("bomb")


# ------------------------------------------------------------------ Invariant 6: Path safety (delete, sweep, export)

def test_invariant6_path_safety_cleanup_and_export(uploads, img_env, saver_graph, tmp_path):
    gen_dir, _ = img_env
    saver, g = saver_graph

    valid_mine = imagegen._save_png(_img_bytes("PNG", color="red"))
    valid_shared = imagegen._save_png(_img_bytes("PNG", color="blue"))
    valid_orphan = imagegen._save_png(_img_bytes("PNG", color="green"))
    outside = tmp_path / "outside.png"
    outside.write_bytes(_img_bytes("PNG", color="yellow"))

    symlink_out = gen_dir / "sym_out.png"
    symlink_out.symlink_to(outside)
    symlink_in = gen_dir / "sym_in.png"
    symlink_in.symlink_to(valid_shared)
    traversal = gen_dir / ".." / "outside.png"

    assert imagegen._in_generated(valid_mine) == valid_mine.resolve()
    assert imagegen._in_generated(outside) is None
    assert imagegen._in_generated(symlink_out) is None
    assert imagegen._in_generated(symlink_in) is None
    assert imagegen._in_generated(traversal) is None

    # delete_generated never touches outside or symlink paths
    assert imagegen.delete_generated([outside, symlink_out, symlink_in, traversal]) == 0
    assert outside.exists() and valid_shared.exists()

    # Store threads referencing valid, shared, and tampered paths
    g.invoke(
        {"messages": [
            HumanMessage("/imagine red", additional_kwargs={"typed": "/imagine red"}),
            AIMessage("AI-generated illustration (model: m)",
                      additional_kwargs={"generated_images": [str(valid_mine), str(valid_shared),
                                                              str(outside), str(symlink_out), str(traversal)]}),
        ]},
        {"configurable": {"thread_id": "A"}},
    )
    g.invoke(
        {"messages": [
            HumanMessage("/imagine blue", additional_kwargs={"typed": "/imagine blue"}),
            AIMessage("AI-generated illustration (model: m)",
                      additional_kwargs={"generated_images": [str(valid_shared)]}),
        ]},
        {"configurable": {"thread_id": "B"}},
    )

    # Export markdown embeds ONLY verified _in_generated paths (never outside/symlink/traversal)
    msgs_a = g.get_state({"configurable": {"thread_id": "A"}}).values["messages"]
    convo_md = export.conversation_markdown(msgs_a)
    assert str(valid_mine.resolve()) in convo_md
    assert imagegen.GENERATED_CAPTION in convo_md
    assert str(outside) not in convo_md
    assert "sym_out.png" not in convo_md

    # _stage_generated_images strips tampered local paths, keeps remote URLs for pandoc --sandbox, stages valid PNGs
    stage_tmp = tmp_path / "stage"
    stage_tmp.mkdir()
    raw_md = (
        f"![{imagegen.GENERATED_CAPTION}]({valid_mine})\n\n"
        f"![bad_out]({outside})\n\n"
        f"![bad_sym]({symlink_out})\n\n"
        "![remote_alt](https://evil.example/a.png)\n"
    )
    staged_md = export._stage_generated_images(raw_md, stage_tmp)
    assert "gen_0.png" in staged_md and (stage_tmp / "gen_0.png").is_file()
    assert str(outside) not in staged_md and "bad_out" in staged_md
    assert "sym_out.png" not in staged_md and "bad_sym" in staged_md
    assert "https://evil.example/a.png" in staged_md

    if export.AVAILABLE:
        pdf_bytes = export.to_pdf.__wrapped__(raw_md, "Gen test")
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            full_txt = "".join(p.get_text() for p in doc)
            n_imgs = sum(len(p.get_images()) for p in doc)
        assert n_imgs == 1
        assert imagegen.GENERATED_CAPTION in full_txt
        assert "remote_alt" in full_txt

    # Deleting thread A removes valid_mine, keeps valid_shared (used by B), and leaves outside untouched
    assert conversations.forget(saver.conn, saver, "A") == 1
    assert not valid_mine.exists() and valid_shared.exists() and outside.exists()

    # Sweep removes aged-out unreferenced generated image only
    old_ts = time.time() - 3 * 86400
    os.utime(valid_orphan, (old_ts, old_ts))
    os.utime(valid_shared, (old_ts, old_ts))
    assert conversations.sweep_uploads(saver.conn, saver) == 1
    assert not valid_orphan.exists() and valid_shared.exists()


# ------------------------------------------------------------------ Invariant 7: Caption safety & UI rendering

def test_invariant7_caption_strips_links_and_researcher_ui_renders_safely(img_env, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    import app_pages.shared as shared
    from ml_researcher import memory, vectordb

    _gen_dir, _ = img_env
    fake_cap = (
        "See [click](https://evil.example/phish) and https://attacker.invalid/x "
        "<img onerror=alert(1)> " + "z" * 400
    )
    fake = _FakeImageClient([_fake_resp([(_img_bytes("PNG"), "image/png")], [fake_cap])])
    monkeypatch.setattr(imagegen, "_get_client", lambda: fake)

    db_path = tmp_path / "ui_img_cp.sqlite"
    monkeypatch.setattr(shared, "CHECKPOINT_DB", db_path)
    monkeypatch.setattr(config, "CHECKPOINT_DB", db_path)
    monkeypatch.setattr(config, "STT_ENABLED", False)
    monkeypatch.setattr(vectordb, "count", lambda: 5)
    monkeypatch.setattr(vectordb, "indexed_files", lambda: {})
    monkeypatch.setattr(memory, "profile", lambda: {})
    monkeypatch.setattr(memory, "all_memories", lambda: [])
    shared.backend.clear()

    try:
        _saver, g = shared.backend()
        reply = runner.run_turn(g, "default", "/imagine attention heads")
        assert "evil.example" not in reply
        assert "attacker.invalid" not in reply
        assert "<img onerror" not in reply
        assert "&lt;img onerror" in reply

        # Also inject a tampered outside path into the same reply to verify UI ignores it
        cfg = {"configurable": {"thread_id": "default"}}
        msgs = g.get_state(cfg).values["messages"]
        ai = msgs[-1]
        valid_p = ai.additional_kwargs["generated_images"][0]
        outside_p = tmp_path / "secret.png"
        outside_p.write_bytes(_img_bytes("PNG"))
        tampered = AIMessage(
            content=ai.content,
            id=ai.id,
            additional_kwargs={"generated_images": [valid_p, str(outside_p)]},
        )
        g.update_state(cfg, {"messages": [tampered]})

        at = AppTest.from_file(str(ROOT / "app_pages" / "researcher.py"), default_timeout=30).run()
        assert not at.exception, f"researcher.py raised: {at.exception}"
        all_md = "\n".join(m.value for m in at.markdown)
        assert "evil.example" not in all_md
        assert "<img onerror" not in all_md
        captions = [c.value for c in at.caption]
        assert any("no longer on disk" in c for c in captions)          # tampered path was refused
        img_els = at.get("image")
        assert len(img_els) == 1
        assert img_els[0].proto.imgs[0].caption == imagegen.GENERATED_CAPTION
    finally:
        shared.backend.clear()


# ------------------------------------------------------------------ Invariant 8: No code exec / no URL fetch AST

def test_invariant8_imagegen_ast_no_code_exec_or_direct_http():
    path = ROOT / "ml_researcher" / "imagegen.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    banned_modules = {"subprocess", "urllib", "urllib3", "requests", "httpx", "pickle", "marshal"}
    banned_calls = {"eval", "exec", "compile"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in banned_modules, f"imports {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] not in banned_modules, f"imports from {node.module}"
            for alias in node.names:
                assert alias.name not in banned_modules, f"imports {alias.name}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                assert node.func.id not in banned_calls, f"calls {node.func.id}()"
            elif isinstance(node.func, ast.Attribute):
                is_re_compile = (
                    node.func.attr == "compile"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "re"
                )
                assert node.func.attr not in {"system", "popen"}, f"calls .{node.func.attr}()"
                if node.func.attr in banned_calls and not is_re_compile:
                    raise AssertionError(f"calls .{node.func.attr}()")


# ------------------------------------------------------------------ Logging: respects LOG_PROMPTS, never logs bytes

def test_logging_respects_log_prompts_and_never_logs_image_bytes(img_env, monkeypatch, caplog):
    png = _img_bytes("PNG")
    monkeypatch.setattr(imagegen, "_get_client", lambda: _FakeImageClient([_fake_resp([(png, "image/png")])]))

    monkeypatch.setattr(config, "LOG_PROMPTS", True)
    with caplog.at_level(logging.INFO, logger="ml_researcher.imagegen"):
        imagegen.generate("secret prompt text")
    rec = next(r for r in caplog.records if getattr(r, "json_fields", {}).get("event") == "image_generated")
    jf = rec.json_fields
    assert jf["model"] == "gemini-3.1-flash-image"
    assert jf["width"] == 64 and jf["height"] == 48 and jf["bytes"] > 0 and isinstance(jf["ms"], int)
    assert jf.get("prompt") == "secret prompt text"
    assert b"\x89PNG" not in repr(jf).encode()

    caplog.clear()
    monkeypatch.setattr(config, "LOG_PROMPTS", False)
    with caplog.at_level(logging.INFO, logger="ml_researcher.imagegen"):
        imagegen.generate("do not log this prompt")
    rec2 = next(r for r in caplog.records if getattr(r, "json_fields", {}).get("event") == "image_generated")
    assert "prompt" not in rec2.json_fields


def test_logging_correlates_request_id_and_thread_id(img_env, saver_graph, monkeypatch, caplog):
    """image_generated / image_refused / image_cap_reached share the turn's request_id and thread_id."""
    _saver, g = saver_graph
    png = _img_bytes("PNG")
    monkeypatch.setattr(config, "IMAGE_DAILY_CAP", 1)
    monkeypatch.setattr(imagegen, "_get_client", lambda: _FakeImageClient([_fake_resp([(png, "image/png")])]))

    with caplog.at_level(logging.INFO):
        runner.run_turn(g, "thread-log-1", "/imagine correlated diagram")
    req_rec = next(r for r in caplog.records if getattr(r, "json_fields", {}).get("event") == "request")
    img_rec = next(r for r in caplog.records if getattr(r, "json_fields", {}).get("event") == "image_generated")
    assert img_rec.json_fields["request_id"] == req_rec.json_fields["request_id"]
    assert img_rec.json_fields["thread_id"] == "thread-log-1"

    caplog.clear()
    with caplog.at_level(logging.INFO):
        runner.run_turn(g, "thread-log-1", "/imagine over daily cap")
    req2 = next(r for r in caplog.records if getattr(r, "json_fields", {}).get("event") == "request")
    cap_rec = next(r for r in caplog.records if getattr(r, "json_fields", {}).get("event") == "image_cap_reached")
    assert cap_rec.json_fields["request_id"] == req2.json_fields["request_id"]
    assert cap_rec.json_fields["thread_id"] == "thread-log-1"


def test_refusal_logs_real_cause_and_tells_no_image_from_declined(img_env, monkeypatch, caplog):
    """The app log keeps the API error / finish reason the chat hides; only policy blocks say 'declined'."""
    def refuse(outcome):
        caplog.clear()
        monkeypatch.setattr(imagegen, "_get_client", lambda: _FakeImageClient([outcome]))
        with caplog.at_level(logging.INFO, logger="ml_researcher.imagegen"), \
                pytest.raises(imagegen.ImageGenError) as exc:
            imagegen.generate("my private prompt")
        rec = next(r for r in caplog.records if getattr(r, "json_fields", {}).get("event") == "image_refused")
        return str(exc.value), rec.json_fields

    monkeypatch.setattr(config, "LOG_PROMPTS", False)
    msg, jf = refuse(_HTTPStatusErr(500, "backend exploded\nfor my private prompt"))
    assert "exploded" not in msg
    assert jf["error"] == "backend exploded for [prompt]"
    assert jf["http_status"] == 500 and jf["error_type"] == "_HTTPStatusErr"

    msg, jf = refuse(_fake_resp([], ["Sparse autoencoders are..."]))      # answered in text
    assert msg == imagegen.NO_IMAGE_MSG and jf["finish_reason"] == "STOP" and jf["text_chars"] > 0
    msg, jf = refuse(_fake_resp([], [], finish_reason="NO_IMAGE"))
    assert msg == imagegen.NO_IMAGE_MSG and jf["finish_reason"] == "NO_IMAGE"

    msg, jf = refuse(_fake_resp([], [], finish_reason="IMAGE_SAFETY"))
    assert msg == imagegen.DECLINED_MSG and jf["finish_reason"] == "IMAGE_SAFETY"
    blocked = types.SimpleNamespace(candidates=None, prompt_feedback=types.SimpleNamespace(block_reason="SAFETY"))
    msg, jf = refuse(blocked)
    assert msg == imagegen.DECLINED_MSG and jf["block_reason"] == "SAFETY"
