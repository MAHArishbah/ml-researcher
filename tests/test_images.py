"""Attached images: saving from any device, transcript cache, cleanup on delete, sweep."""
import io
import os
import time
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from PIL import Image

from ml_researcher import conversations


def _jpeg(size=(400, 300), orientation=None, color="white") -> bytes:
    im = Image.new("RGB", size, color)
    buf = io.BytesIO()
    if orientation:
        ex = im.getexif()
        ex[0x0112] = orientation
        im.save(buf, "JPEG", exif=ex)
    else:
        im.save(buf, "JPEG")
    return buf.getvalue()


def test_phone_photo_is_upright_and_shrunk(uploads):
    p = uploads.save_upload(_jpeg((4000, 3000), orientation=6))        # stored landscape, shot portrait
    assert Image.open(p).size == (1536, 2048)
    assert p.parent == uploads.UPLOADS and p.suffix == ".jpg"


def test_transparent_image_stays_png(uploads):
    buf = io.BytesIO()
    Image.new("RGBA", (300, 300)).save(buf, "WEBP")
    assert uploads.save_upload(buf.getvalue()).suffix == ".png"


def test_heic_if_supported(uploads):
    if not uploads.HEIC_OK:
        pytest.skip("pillow-heif not installed")
    buf = io.BytesIO()
    Image.new("RGB", (800, 600), "red").save(buf, "HEIF")
    assert uploads.save_upload(buf.getvalue()).suffix == ".jpg"


def test_same_image_is_stored_once(uploads):
    assert uploads.save_upload(_jpeg()) == uploads.save_upload(_jpeg())
    assert len(list(uploads.UPLOADS.iterdir())) == 1


def test_bad_file_is_rejected(uploads):
    with pytest.raises(ValueError, match="not a readable image"):
        uploads.save_upload(b"not an image")


def test_transcript_is_read_once_per_image(uploads, monkeypatch):
    from tests.conftest import FakeLLM
    fake = FakeLLM(AIMessage("$E = mc^2$"))
    monkeypatch.setattr(uploads, "_vision_llm", lambda: fake)
    p = uploads.save_upload(_jpeg())
    assert uploads.describe_image(p) == "$E = mc^2$"
    assert uploads.describe_image(p) == "$E = mc^2$"                   # any question: cache hit
    assert len(fake.calls) == 1


def _store(graph, thread, paths):
    q = HumanMessage("q", additional_kwargs={"images": [str(p) for p in paths], "typed": "q"})
    graph.invoke({"messages": [q, AIMessage("a")]}, {"configurable": {"thread_id": thread}})


def test_delete_keeps_shared_images_and_outside_files(uploads, saver_graph, tmp_path):
    saver, graph = saver_graph
    mine = uploads.save_upload(_jpeg(color="red"))
    shared = uploads.save_upload(_jpeg(color="blue"))
    outside = tmp_path / "elsewhere.jpg"
    outside.write_bytes(b"keep me")
    uploads._cache[uploads._upload_key(mine.read_bytes()) + uploads.CHAT_KEY] = "transcript"
    _store(graph, "A", [mine, shared, outside])
    _store(graph, "B", [shared])
    assert conversations.forget(saver.conn, saver, "A") == 1
    assert not mine.exists() and shared.exists() and outside.exists()
    assert uploads._cache == {}                                         # its transcript went too


def test_sweep_only_removes_old_unused_images(uploads, saver_graph):
    saver, graph = saver_graph
    used = uploads.save_upload(_jpeg(color="red"))
    old = uploads.save_upload(_jpeg(color="green"))
    fresh = uploads.save_upload(_jpeg(color="blue"))                   # e.g. waiting to be resent after Stop
    long_ago = time.time() - 3 * 86400
    for p in (used, old):
        os.utime(p, (long_ago, long_ago))
    _store(graph, "A", [used])
    assert conversations.sweep_uploads(saver.conn, saver) == 1
    assert used.exists() and not old.exists() and fresh.exists()


def test_image_paths_of_unknown_thread_is_empty(saver_graph):
    saver, _ = saver_graph
    assert conversations.image_paths(saver, "nope") == set()


def test_delete_never_touches_files_outside_uploads(uploads, tmp_path):
    outside = tmp_path / "notes.pdf"
    outside.write_bytes(b"x")
    assert uploads.delete_uploads([outside, Path("/etc/hostname"), uploads.UPLOADS / ".." / "notes.pdf"]) == 0
    assert outside.exists()
