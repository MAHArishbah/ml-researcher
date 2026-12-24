"""Memory is handed back after every PDF, also a broken one, and never at the cost of the text."""
import pymupdf
import pytest

from ml_researcher import readers


def _pdf() -> bytes:
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Natural gradient descent uses the Fisher metric.")
    return doc.tobytes()


def test_given_back_after_each_pdf(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(readers, "_give_memory_back", lambda: calls.append(1))
    (tmp_path / "a.pdf").write_bytes(_pdf())
    assert "Fisher metric" in readers.read_sections(tmp_path / "a.pdf", max_vision_pages=0)[0][1]
    assert "Fisher metric" in readers.pdf_bytes_sections(_pdf())[1][0][1]
    with pytest.raises(pymupdf.FileDataError):
        readers.pdf_bytes_sections(b"not a pdf")
    assert len(calls) == 3


def test_a_system_without_malloc_trim_is_fine(monkeypatch):
    def missing(name):
        raise OSError("no such library")
    monkeypatch.setattr(readers.ctypes, "CDLL", missing)
    readers._give_memory_back()
