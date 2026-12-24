"""The picture cache is emptied while a long PDF is read, and the text of every page is still there."""
import pymupdf

from ml_researcher import readers


def test_cache_emptied_every_few_pages(tmp_path, monkeypatch):
    doc = pymupdf.open()
    for n in range(1, 10):
        doc.new_page().insert_text((72, 72), f"Unique sentence number {n} about gradient flow.")
    doc.save(tmp_path / "long.pdf")
    calls = []
    real = pymupdf.TOOLS.store_shrink
    monkeypatch.setattr(pymupdf.TOOLS, "store_shrink", lambda pct: calls.append(pct) or real(pct), raising=False)
    text = "\n".join(t for _, t in readers.read_sections(tmp_path / "long.pdf", max_vision_pages=0))
    assert all(f"Unique sentence number {n} " in text for n in range(1, 10))
    assert calls == [100] * (9 // readers.CACHE_PAGES)
