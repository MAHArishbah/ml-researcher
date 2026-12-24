"""PDFs read in the helper process give the same results, errors and captions as reading them in the app."""
import os
import subprocess
import sys
import time

import pymupdf
import pytest

from ml_researcher import attachments, pdfworker, readers


def _pdf(pages=3, text="1 Fisher metric\nNatural gradient text. " * 12, toc=True, picture=False) -> bytes:
    doc = pymupdf.open()
    for n in range(pages):
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 545, 400), f"{text}\npage {n}")
        for i in range(5):
            page.draw_line((50, 500 + 20 * i), (450, 500 + 20 * i))
            page.draw_line((50 + 100 * i, 500), (50 + 100 * i, 580))
        for r in range(4):
            for c in range(4):
                page.insert_text((55 + 100 * c, 514 + 20 * r), f"r{r}c{c}")
        if picture:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 300, 300))
            pix.clear_with(90)
            page.insert_image(pymupdf.Rect(50, 420, 450, 820), pixmap=pix)
    if toc:
        doc.set_toc([[1, "Intro \ud83d\ude00".encode("utf-16", "surrogatepass").decode("utf-16"), 1], [2, "Metric", 2]])
    return doc.tobytes()


@pytest.fixture
def helper(monkeypatch):
    monkeypatch.setattr(pdfworker, "_on", True)
    monkeypatch.setattr(pdfworker, "_free", [])
    yield pdfworker
    for h in pdfworker._free:
        h.close()


def _here(monkeypatch, fn, *args, **kwargs):
    with monkeypatch.context() as m:
        m.setattr(pdfworker, "_on", False)
        return fn(*args, **kwargs)


def test_same_results_from_one_helper(helper, monkeypatch, tmp_path):
    p = tmp_path / "paper é.pdf"
    p.write_bytes(_pdf())
    calls = [(readers.read_sections, (p, 0)), (readers.pdf_bytes_sections, (p.read_bytes(),)),
             (readers.pdf_page_count, (p,)), (readers.pdf_page_png, (p, 2)), (readers.pdf_page_text, (p, 1)),
             (readers.pdf_interesting_pages, (p,)), (readers.check_pdf, (p.read_bytes(),))]
    for fn, args in calls:
        assert fn(*args) == _here(monkeypatch, fn, *args), fn.__name__
    assert "| r0c0 |" in readers.pdf_page_text(p, 1)
    assert len(helper._free) == 1


def test_same_errors(helper, monkeypatch):
    locked = pymupdf.open(stream=_pdf(1), filetype="pdf").tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="x", user_pw="x")
    for blob in (locked, b"not a pdf", b"%PDF-1.4 broken"):
        with pytest.raises(ValueError) as there:
            attachments.validate_document(blob, "pdf")
        with pytest.raises(ValueError) as here:
            _here(monkeypatch, attachments.validate_document, blob, "pdf")
        assert str(there.value) == str(here.value)
    assert len(helper._free) == 1                                   # an error of the function doesn't end the helper


def test_captions_are_made_by_the_app(helper, monkeypatch, tmp_path):
    p = tmp_path / "figures.pdf"
    p.write_bytes(_pdf(2, picture=True))
    seen = []
    monkeypatch.setattr(readers, "caption", lambda *a, **k: seen.append((a, k)) or f"CAP {len(seen)}")
    there, sent = readers.read_sections(p, 2), list(seen)
    seen.clear()
    assert there == _here(monkeypatch, readers.read_sections, p, 2) and sent == seen and len(sent) == 2
    assert "CAP 2" in str(there)


def test_a_failed_caption_raises_as_before(helper, monkeypatch, tmp_path):
    p = tmp_path / "figures.pdf"
    p.write_bytes(_pdf(1, picture=True))
    problem = ConnectionError("no network")

    def fail(*args, **kwargs):
        raise problem
    monkeypatch.setattr(readers, "caption", fail)
    with pytest.raises(ConnectionError) as e:
        readers.read_sections(p, 1)
    assert e.value is problem and not helper._free                  # stuck in the middle of a page: not reused
    assert readers.pdf_page_count(p) == 1


def test_idle_helper_exits_and_the_next_call_starts_another(helper, monkeypatch, tmp_path):
    monkeypatch.setattr(pdfworker, "IDLE_SECONDS", 0.3)
    p = tmp_path / "a.pdf"
    p.write_bytes(_pdf(2))
    assert readers.pdf_page_count(p) == 2
    first = helper._free[0].proc
    assert first.wait(timeout=20) == 0
    assert readers.pdf_page_count(p) == 2 and helper._free[0].proc.pid != first.pid


def test_a_crash_ends_the_helper_not_the_app(helper, monkeypatch, tmp_path):
    p = tmp_path / "a.pdf"
    p.write_bytes(_pdf(1, picture=True))
    monkeypatch.setattr(readers, "caption", lambda *a, **k: helper_proc[0].kill() or "x")
    helper_proc = []
    real = pdfworker._Helper.call
    monkeypatch.setattr(pdfworker._Helper, "call", lambda self, *a: helper_proc.append(self.proc) or real(self, *a))
    with pytest.raises(pdfworker.HelperDied):
        readers.read_sections(p, 1)
    assert readers.pdf_page_count(p) == 1


def test_reads_in_the_app_when_no_helper_can_start(helper, monkeypatch, tmp_path):
    p = tmp_path / "a.pdf"
    p.write_bytes(_pdf(2))

    def refuse(*args, **kwargs):
        raise BlockingIOError("Resource temporarily unavailable")
    monkeypatch.setattr(pdfworker.subprocess, "Popen", refuse)
    assert readers.pdf_page_count(p) == 2


def test_app_never_loads_the_pdf_library_and_the_helper_ends_with_it(tmp_path):
    p = tmp_path / "a.pdf"
    p.write_bytes(_pdf(2))
    code = ("import sys; from pathlib import Path; from ml_researcher import pdfworker, readers; pdfworker.use(); "
            f"n = readers.pdf_page_count(Path({str(p)!r})); "
            "print(n, 'pymupdf' in sys.modules, pdfworker._free[0].proc.pid)")
    done = subprocess.run([sys.executable, "-c", code], cwd=readers.Path(__file__).resolve().parent.parent,
                          capture_output=True, text=True, timeout=120, env={**os.environ, "HOME": str(tmp_path)})
    assert done.returncode == 0, done.stderr[-2000:]
    n, loaded, pid = done.stdout.split()[-3:]
    assert (n, loaded) == ("2", "False")
    end = time.monotonic() + 20
    while os.path.exists(f"/proc/{pid}") and time.monotonic() < end:
        time.sleep(0.05)
    assert not os.path.exists(f"/proc/{pid}")
